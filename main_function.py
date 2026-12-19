from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from audio import preparar_audio
from diarizacion import diarizar
from transcripcion import transcribir
from fusion import fusionar_ramas


# ============================================================
# UTILIDADES GENERALES
# ============================================================

def formatear_tiempo(segundos: float) -> str:
    """
    Convierte segundos a formato HH:MM:SS.ss
    """
    horas = int(segundos // 3600)
    minutos = int((segundos % 3600) // 60)
    segundos_restantes = segundos % 60

    return (
        f"{horas:02d}:"
        f"{minutos:02d}:"
        f"{segundos_restantes:05.2f}"
    )


def normalizar_nombre(texto: str) -> str:
    """
    Convierte un texto en una cadena segura para nombres de archivo.
    """
    texto = texto.strip().lower()

    texto = re.sub(
        r"[^a-zA-Z0-9_\-]+",
        "_",
        texto,
    )

    texto = re.sub(
        r"_+",
        "_",
        texto,
    )

    return texto.strip("_")


def obtener_version_paquete(nombre: str) -> str | None:
    """
    Devuelve la versión instalada de un paquete Python.
    """
    try:
        return importlib.metadata.version(nombre)
    except importlib.metadata.PackageNotFoundError:
        return None


# ============================================================
# INFORMACIÓN DEL SISTEMA
# ============================================================

def obtener_ram_gb() -> float | None:

    # Primero intentamos usar psutil si está disponible.
    try:
        import psutil

        return round(
            psutil.virtual_memory().total / (1024 ** 3),
            2,
        )

    except ImportError:
        pass

    sistema = platform.system()

    # --------------------------------------------------------
    # Windows
    # --------------------------------------------------------

    if sistema == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            memoria = MEMORYSTATUSEX()
            memoria.dwLength = ctypes.sizeof(MEMORYSTATUSEX)

            ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(memoria)
            )

            return round(
                memoria.ullTotalPhys / (1024 ** 3),
                2,
            )

        except Exception:
            return None

    # --------------------------------------------------------
    # macOS
    # --------------------------------------------------------

    if sistema == "Darwin":
        try:
            resultado = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
            )

            bytes_ram = int(resultado.stdout.strip())

            return round(
                bytes_ram / (1024 ** 3),
                2,
            )

        except Exception:
            return None

    # --------------------------------------------------------
    # Linux
    # --------------------------------------------------------

    try:
        paginas = os.sysconf("SC_PHYS_PAGES")
        tamano_pagina = os.sysconf("SC_PAGE_SIZE")

        return round(
            paginas * tamano_pagina / (1024 ** 3),
            2,
        )

    except Exception:
        return None


def obtener_gpu() -> list[str]:

    sistema = platform.system()

    # --------------------------------------------------------
    # NVIDIA
    # --------------------------------------------------------

    try:
        resultado = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if resultado.returncode == 0:

            gpus = [
                linea.strip()
                for linea in resultado.stdout.splitlines()
                if linea.strip()
            ]

            if gpus:
                return gpus

    except Exception:
        pass

    # --------------------------------------------------------
    # Windows: detectar también Intel/AMD
    # --------------------------------------------------------

    if sistema == "Windows":

        try:
            comando = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object -ExpandProperty Name"
            )

            resultado = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    comando,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if resultado.returncode == 0:

                gpus = [
                    linea.strip()
                    for linea in resultado.stdout.splitlines()
                    if linea.strip()
                ]

                if gpus:
                    return gpus

        except Exception:
            pass

    # --------------------------------------------------------
    # macOS
    # --------------------------------------------------------

    if sistema == "Darwin":

        procesador = platform.processor()
        arquitectura = platform.machine()

        if arquitectura.lower() in {
            "arm64",
            "aarch64",
        }:

            return [
                f"Apple Silicon ({procesador or arquitectura})"
            ]

    return []


def obtener_version_ffmpeg() -> str | None:

    try:
        resultado = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if resultado.returncode == 0:

            primera_linea = resultado.stdout.splitlines()[0]

            return primera_linea.strip()

    except Exception:
        pass

    return None


def obtener_metadata_sistema() -> dict:

    cpu = (
        platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER")
        or "unknown"
    )

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "architecture": platform.machine(),

        "cpu": cpu,
        "logical_cores": os.cpu_count(),

        "ram_gb": obtener_ram_gb(),

        "gpus_detected": obtener_gpu(),

        "python_version": sys.version.split()[0],

        "ffmpeg": obtener_version_ffmpeg(),

        "packages": {
            "faster_whisper": obtener_version_paquete(
                "faster-whisper"
            ),
            "pyannote_audio": obtener_version_paquete(
                "pyannote.audio"
            ),
            "torch": obtener_version_paquete(
                "torch"
            ),
            "torchcodec": obtener_version_paquete(
                "torchcodec"
            ),
            "av": obtener_version_paquete(
                "av"
            ),
            "mlx_whisper": obtener_version_paquete(
                "mlx-whisper"
            ),
        },
    }


# ============================================================
# NOMBRE DEL EXPERIMENTO
# ============================================================

def construir_id_experimento(
    archivo: Path,
    modo_transcripcion: str,
    dispositivo_asr: str,
    dispositivo_diarizacion: str,
    min_hablantes: int,
    max_hablantes: int,
    nombre_experimento: str | None = None,
) -> str:

    partes = [
        normalizar_nombre(archivo.stem),
        normalizar_nombre(modo_transcripcion),
        f"asr-{normalizar_nombre(dispositivo_asr)}",
        f"diar-{normalizar_nombre(dispositivo_diarizacion)}",
        f"spk{min_hablantes}-{max_hablantes}",
    ]

    if nombre_experimento:
        partes.append(
            normalizar_nombre(nombre_experimento)
        )

    return "__".join(partes)


# ============================================================
# PROCESAMIENTO DE UNA RAMA
# ============================================================

def procesar_rama(
    *,
    audio: str | Path,
    etiqueta_rama: str,
    speaker_prefix: str,
    min_speakers: int,
    max_speakers: int,
    idioma: str,
    modo_transcripcion: str,
    dispositivo_asr: str,
    dispositivo_diarizacion: str,
    carpeta_temp: str | Path,
    id_experimento: str,
) -> dict:

    print(
        f"\n--- Procesando {etiqueta_rama} ---"
    )


    # ========================================================
    # DIARIZACIÓN
    # ========================================================

    print(
        f"\nIniciando diarización "
        f"{etiqueta_rama}..."
    )

    inicio_diarizacion = time.perf_counter()

    resultado_diarizacion = diarizar(
        audio_entrada=audio,
        carpeta_temp=carpeta_temp,
        nombre_salida=(
            f"{id_experimento}"
            f"__diarizacion_"
            f"{etiqueta_rama.lower()}"
        ),
        speaker_prefix=speaker_prefix,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        dispositivo=dispositivo_diarizacion,
    )

    tiempo_diarizacion = (
        time.perf_counter()
        - inicio_diarizacion
    )

    print(
        f"\nTiempo diarización "
        f"{etiqueta_rama}: "
        f"{formatear_tiempo(tiempo_diarizacion)}"
    )

    # ========================================================
    # TRANSCRIPCIÓN
    # ========================================================

    print(
        f"\nIniciando transcripción "
        f"{etiqueta_rama}..."
    )

    inicio_transcripcion = time.perf_counter()

    resultado_transcripcion = transcribir(
        audio_entrada=audio,
        carpeta_temp=carpeta_temp,
        nombre_salida=(
            f"{id_experimento}"
            f"__transcripcion_"
            f"{etiqueta_rama.lower()}"
        ),
        idioma=idioma,
        modo=modo_transcripcion,
        dispositivo=dispositivo_asr,
    )

    tiempo_transcripcion = (
        time.perf_counter()
        - inicio_transcripcion
    )

    print(
        f"\nTiempo transcripción "
        f"{etiqueta_rama}: "
        f"{formatear_tiempo(tiempo_transcripcion)}"
    )

    return {
        "label": etiqueta_rama,
        "audio": str(audio),

        "diarizacion_json":
            resultado_diarizacion["json_exclusiva"],

        "transcripcion_json":
            resultado_transcripcion["json"],

        "modelo_diarizacion":
            resultado_diarizacion["modelo"],

        "modelo_transcripcion":
            resultado_transcripcion["modelo"],

        "backend_transcripcion":
            resultado_transcripcion["backend"],

        "compute_type_transcripcion":
            resultado_transcripcion.get("compute_type"),

        "dispositivo_asr_efectivo":
            resultado_transcripcion.get(
                "dispositivo",
                dispositivo_asr,
            ),

        "dispositivo_diarizacion_efectivo":
            resultado_diarizacion.get(
                "dispositivo",
                dispositivo_diarizacion,
            ),

        "speakers_detectados":
            resultado_diarizacion["speakers"],

        "cantidad_speakers_detectados":
            len(resultado_diarizacion["speakers"]),

        # Parámetros
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,

        "dispositivo_diarizacion":
            dispositivo_diarizacion,

        "dispositivo_asr":
            dispositivo_asr,

        # Métricas
        "tiempo_diarizacion":
            tiempo_diarizacion,

        "tiempo_transcripcion":
            tiempo_transcripcion,
    }


# ============================================================
# ENRIQUECER JSON FINAL
# ============================================================

def enriquecer_json_resultado(
    *,
    ruta_json: Path,
    id_experimento: str,
    metadata_sistema: dict,
    configuracion: dict,
    ramas: list[dict],
    tiempo_audio: float,
    tiempo_fusion: float,
    tiempo_total: float,
) -> None:

    datos = json.loads(
        ruta_json.read_text(
            encoding="utf-8"
        )
    )

    processing = datos.setdefault(
        "processing",
        {},
    )

    # ========================================================
    # IDENTIFICACIÓN DEL EXPERIMENTO
    # ========================================================

    processing["experiment"] = {
        "id": id_experimento,
    }

    # ========================================================
    # HARDWARE / SOFTWARE
    # ========================================================

    processing["environment"] = (
        metadata_sistema
    )

    # ========================================================
    # CONFIGURACIÓN
    # ========================================================

    processing["configuration"] = (
        configuracion
    )

    # ========================================================
    # DETALLE POR RAMA
    # ========================================================

    processing["branch_configuration"] = []

    for rama in ramas:

        processing[
            "branch_configuration"
        ].append(
            {
                "label": rama["label"],

                "min_speakers":
                    rama["min_speakers"],

                "max_speakers":
                    rama["max_speakers"],

                "diarization_device":
                    rama[
                        "dispositivo_diarizacion_efectivo"
                    ],

                "asr_device":
                    rama[
                        "dispositivo_asr_efectivo"
                    ],

                "diarization_model":
                    rama[
                        "modelo_diarizacion"
                    ],

                "transcription_model":
                    rama[
                        "modelo_transcripcion"
                    ],

                "transcription_backend":
                    rama[
                        "backend_transcripcion"
                    ],

                "transcription_compute_type":
                    rama[
                        "compute_type_transcripcion"
                    ],

                "detected_speaker_count":
                    rama[
                        "cantidad_speakers_detectados"
                    ],

                "detected_speakers":
                    rama[
                        "speakers_detectados"
                    ],
            }
        )

    # ========================================================
    # TIEMPOS
    # ========================================================

    tiempo_diarizacion_total = sum(
        rama["tiempo_diarizacion"]
        for rama in ramas
    )

    tiempo_transcripcion_total = sum(
        rama["tiempo_transcripcion"]
        for rama in ramas
    )

    timing = {
        "audio_preparation_seconds":
            round(tiempo_audio, 4),

        "diarization_seconds":
            round(
                tiempo_diarizacion_total,
                4,
            ),

        "transcription_seconds":
            round(
                tiempo_transcripcion_total,
                4,
            ),

        "fusion_seconds":
            round(tiempo_fusion, 4),

        "total_seconds":
            round(tiempo_total, 4),

        "branches": [],
    }

    for rama in ramas:

        timing["branches"].append(
            {
                "label": rama["label"],

                "diarization_seconds":
                    round(
                        rama[
                            "tiempo_diarizacion"
                        ],
                        4,
                    ),

                "transcription_seconds":
                    round(
                        rama[
                            "tiempo_transcripcion"
                        ],
                        4,
                    ),
            }
        )

    processing[
        "timing_seconds"
    ] = timing

    # ========================================================
    # REALTIME FACTOR
    # ========================================================

    duracion_audio = (
        datos
        .get("call", {})
        .get("audio", {})
        .get("duration_seconds")
    )

    if (
        duracion_audio is not None
        and duracion_audio > 0
    ):

        processing[
            "realtime_factor"
        ] = {
            "diarization": round(
                tiempo_diarizacion_total
                / duracion_audio,
                4,
            ),

            "transcription": round(
                tiempo_transcripcion_total
                / duracion_audio,
                4,
            ),

            "total": round(
                tiempo_total
                / duracion_audio,
                4,
            ),
        }

    # ========================================================
    # ACTUALIZAR OUTPUT ID
    # ========================================================

    if "call" in datos:
        datos["call"][
            "output_id"
        ] = id_experimento

    ruta_json.write_text(
        json.dumps(
            datos,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# FUNCIÓN PRINCIPAL REUTILIZABLE
# ============================================================

def procesar_llamada(
    *,
    archivo_entrada: str | Path,

    nombre_ejecutivo: str | None = None,

    nombre_cliente: str | None = None,

    terceros_posibles: bool = True,

    idioma: str = "es",

    # Audio mono
    min_hablantes: int = 2,
    max_hablantes: int = 3,

    # Audio dual-channel
    min_hablantes_por_canal: int = 1,
    max_hablantes_por_canal: int = 2,

    modo_canales: str = "auto",

    umbral_correlacion_duplicado: float = 0.95,

    # calidad -> large-v3
    # rapido  -> large-v3-turbo
    modo_transcripcion: str = "rapido",

    # Preparados desde ahora para futuros benchmarks.
    dispositivo_asr: str = "cpu",
    dispositivo_diarizacion: str = "cpu",

    carpeta_temp: str | Path = "temp",
    carpeta_salida: str | Path = "output",

    # Permite distinguir repeticiones:
    # run01, run02, etc.
    nombre_experimento: str | None = None,
) -> dict:

    # ========================================================
    # VALIDACIONES
    # ========================================================

    modo_transcripcion = (
        modo_transcripcion
        .lower()
        .strip()
    )

    dispositivo_asr = (
        dispositivo_asr
        .lower()
        .strip()
    )

    dispositivo_diarizacion = (
        dispositivo_diarizacion
        .lower()
        .strip()
    )

    # Metadata opcional de participantes.
    # No implica asignación de identidad a SPEAKER_XX.
    if isinstance(nombre_ejecutivo, str):
        nombre_ejecutivo = nombre_ejecutivo.strip() or None

    if isinstance(nombre_cliente, str):
        nombre_cliente = nombre_cliente.strip() or None

    if modo_transcripcion not in {
        "calidad",
        "rapido",
    }:
        raise ValueError(
            "modo_transcripcion debe ser "
            "'calidad' o 'rapido'."
        )

    archivo = (
        Path(archivo_entrada)
        .expanduser()
        .resolve()
    )

    if not archivo.exists():
        raise FileNotFoundError(
            f"No existe el audio: {archivo}"
        )

    carpeta_temp = (
        Path(carpeta_temp)
        .expanduser()
        .resolve()
    )

    carpeta_salida = (
        Path(carpeta_salida)
        .expanduser()
        .resolve()
    )

    carpeta_temp.mkdir(
        parents=True,
        exist_ok=True,
    )

    carpeta_salida.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # ID DEL EXPERIMENTO
    # ========================================================

    id_experimento = (
        construir_id_experimento(
            archivo=archivo,

            modo_transcripcion=
                modo_transcripcion,

            dispositivo_asr=
                dispositivo_asr,

            dispositivo_diarizacion=
                dispositivo_diarizacion,

            min_hablantes=
                min_hablantes,

            max_hablantes=
                max_hablantes,

            nombre_experimento=
                nombre_experimento,
        )
    )

    # ========================================================
    # CRONÓMETRO TOTAL
    # ========================================================

    inicio_total = (
        time.perf_counter()
    )

    print("=" * 72)
    print("CALL TRANSCRIBER v0.3")
    print("=" * 72)

    print(
        f"Experimento:      "
        f"{id_experimento}"
    )

    print(
        f"Archivo:          "
        f"{archivo}"
    )

    print(
        f"Ejecutivo:        "
        f"{nombre_ejecutivo if nombre_ejecutivo is not None else 'null'}"
    )

    print(
        f"Cliente esperado: "
        f"{nombre_cliente if nombre_cliente is not None else 'null'}"
    )

    print(
        f"Modo canales:     "
        f"{modo_canales}"
    )

    print(
        f"Modo ASR:         "
        f"{modo_transcripcion}"
    )

    print(
        f"Device ASR:       "
        f"{dispositivo_asr}"
    )

    print(
        f"Device diar.:     "
        f"{dispositivo_diarizacion}"
    )

    print(
        f"Hablantes mono:   "
        f"{min_hablantes}-"
        f"{max_hablantes}"
    )

    print("=" * 72)

    # ========================================================
    # METADATA DEL SISTEMA
    # ========================================================

    metadata_sistema = (
        obtener_metadata_sistema()
    )

    # ========================================================
    # 1. PREPARACIÓN DE AUDIO
    # ========================================================

    print(
        "\n[1/4] "
        "Inspeccionando y preparando audio..."
    )

    inicio_audio = (
        time.perf_counter()
    )

    preparacion = preparar_audio(
        archivo_entrada=archivo,
        carpeta_temp=carpeta_temp,
        modo_canales=modo_canales,

        umbral_correlacion_duplicado=
            umbral_correlacion_duplicado,
    )

    tiempo_audio = (
        time.perf_counter()
        - inicio_audio
    )

    estrategia = (
        preparacion["strategy"]
    )

    metadata_audio = (
        preparacion["metadata"]
    )

    print(
        f"\nEstrategia seleccionada: "
        f"{estrategia}"
    )

    print(
        f"Tiempo preparación audio: "
        f"{formatear_tiempo(tiempo_audio)}"
    )

    ramas = []

    # ========================================================
    # 2 + 3. DIARIZACIÓN Y TRANSCRIPCIÓN
    # ========================================================

    print(
        "\n[2/4 + 3/4] "
        "Diarización y transcripción..."
    )

    if estrategia == "mono":

        ramas.append(
            procesar_rama(
                audio=
                    preparacion[
                        "audio_files"
                    ][0],

                etiqueta_rama="MONO",

                speaker_prefix="",

                min_speakers=
                    min_hablantes,

                max_speakers=
                    max_hablantes,

                idioma=idioma,

                modo_transcripcion=
                    modo_transcripcion,

                dispositivo_asr=
                    dispositivo_asr,

                dispositivo_diarizacion=
                    dispositivo_diarizacion,

                carpeta_temp=
                    carpeta_temp,

                id_experimento=
                    id_experimento,
            )
        )

    elif estrategia == "per_channel":

        ramas.append(
            procesar_rama(
                audio=
                    preparacion[
                        "audio_files"
                    ][0],

                etiqueta_rama="SIDE_A",

                speaker_prefix=
                    "SIDE_A_",

                min_speakers=
                    min_hablantes_por_canal,

                max_speakers=
                    max_hablantes_por_canal,

                idioma=idioma,

                modo_transcripcion=
                    modo_transcripcion,

                dispositivo_asr=
                    dispositivo_asr,

                dispositivo_diarizacion=
                    dispositivo_diarizacion,

                carpeta_temp=
                    carpeta_temp,

                id_experimento=
                    id_experimento,
            )
        )

        ramas.append(
            procesar_rama(
                audio=
                    preparacion[
                        "audio_files"
                    ][1],

                etiqueta_rama="SIDE_B",

                speaker_prefix=
                    "SIDE_B_",

                min_speakers=
                    min_hablantes_por_canal,

                max_speakers=
                    max_hablantes_por_canal,

                idioma=idioma,

                modo_transcripcion=
                    modo_transcripcion,

                dispositivo_asr=
                    dispositivo_asr,

                dispositivo_diarizacion=
                    dispositivo_diarizacion,

                carpeta_temp=
                    carpeta_temp,

                id_experimento=
                    id_experimento,
            )
        )

    else:

        raise RuntimeError(
            "Estrategia no soportada: "
            f"{estrategia}"
        )

    # ========================================================
    # 4. FUSIÓN
    # ========================================================

    print(
        "\n[4/4] "
        "Fusionando resultados..."
    )

    inicio_fusion = (
        time.perf_counter()
    )

    rutas_originales = fusionar_ramas(
        ramas=ramas,
        archivo_origen=archivo,
        metadata_audio=metadata_audio,
        estrategia_audio=estrategia,
        nombre_ejecutivo=
            nombre_ejecutivo,
        nombre_cliente=
            nombre_cliente,
        terceros_posibles=
            terceros_posibles,
        idioma=idioma,
        carpeta_salida=
            carpeta_salida,
    )

    tiempo_fusion = (
        time.perf_counter()
        - inicio_fusion
    )

    # ========================================================
    # RENOMBRAR RESULTADOS
    # ========================================================

    ruta_txt_original = Path(
        rutas_originales["txt"]
    )

    ruta_json_original = Path(
        rutas_originales["json"]
    )

    ruta_txt = (
        carpeta_salida
        / f"{id_experimento}.txt"
    )

    ruta_json = (
        carpeta_salida
        / f"{id_experimento}.json"
    )

    if (
        ruta_txt_original.resolve()
        != ruta_txt.resolve()
    ):
        ruta_txt_original.replace(
            ruta_txt
        )

    if (
        ruta_json_original.resolve()
        != ruta_json.resolve()
    ):
        ruta_json_original.replace(
            ruta_json
        )

    # ========================================================
    # TIEMPO TOTAL
    # ========================================================

    tiempo_total = (
        time.perf_counter()
        - inicio_total
    )

    # ========================================================
    # CONFIGURACIÓN PARA JSON
    # ========================================================

    configuracion = {
        "language": idioma,

        "channel_mode":
            modo_canales,

        "duplicate_channel_correlation_threshold":
            umbral_correlacion_duplicado,

        "transcription_mode":
            modo_transcripcion,

        "asr_device":
            dispositivo_asr,

        "diarization_device":
            dispositivo_diarizacion,

        "speakers": {
            "mono": {
                "min":
                    min_hablantes,

                "max":
                    max_hablantes,
            },

            "per_channel": {
                "min":
                    min_hablantes_por_canal,

                "max":
                    max_hablantes_por_canal,
            },
        },

        "third_parties_possible":
            terceros_posibles,
    }

    # ========================================================
    # ENRIQUECER JSON
    # ========================================================

    enriquecer_json_resultado(
        ruta_json=ruta_json,

        id_experimento=
            id_experimento,

        metadata_sistema=
            metadata_sistema,

        configuracion=
            configuracion,

        ramas=ramas,

        tiempo_audio=
            tiempo_audio,

        tiempo_fusion=
            tiempo_fusion,

        tiempo_total=
            tiempo_total,
    )

    # ========================================================
    # RESUMEN
    # ========================================================

    print(
        "\n"
        + "=" * 72
    )

    print(
        "PROCESO TERMINADO"
    )

    print(
        "=" * 72
    )

    print(
        f"TXT : {ruta_txt}"
    )

    print(
        f"JSON: {ruta_json}"
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "TIEMPOS DE PROCESAMIENTO"
    )

    print(
        "=" * 72
    )

    print(
        f"Preparación audio       : "
        f"{formatear_tiempo(tiempo_audio)}"
    )

    for rama in ramas:

        print(
            f"Diarización "
            f"{rama['label']:<11}: "
            f"{formatear_tiempo(
                rama['tiempo_diarizacion']
            )}"
        )

        print(
            f"Transcripción "
            f"{rama['label']:<9}: "
            f"{formatear_tiempo(
                rama['tiempo_transcripcion']
            )}"
        )

    print(
        f"Fusión                  : "
        f"{formatear_tiempo(tiempo_fusion)}"
    )

    print(
        "-" * 72
    )

    print(
        f"TOTAL                   : "
        f"{formatear_tiempo(tiempo_total)}"
    )

    print(
        "=" * 72
    )

    # ========================================================
    # DEVOLVER RESULTADOS PARA BATCH / BENCHMARKS
    # ========================================================

    duracion_audio = (
        metadata_audio.get(
            "duration_seconds"
        )
    )

    return {
        "experiment_id":
            id_experimento,

        "txt":
            ruta_txt,

        "json":
            ruta_json,

        "audio_duration_seconds":
            duracion_audio,

        "audio_strategy":
            estrategia,

        "nombre_ejecutivo":
            nombre_ejecutivo,

        "nombre_cliente":
            nombre_cliente,

        "transcription_mode":
            modo_transcripcion,

        "asr_device":
            dispositivo_asr,

        "diarization_device":
            dispositivo_diarizacion,

        "min_speakers":
            min_hablantes,

        "max_speakers":
            max_hablantes,

        "branches":
            ramas,

        "timing": {
            "audio_preparation":
                tiempo_audio,

            "diarization":
                sum(
                    r[
                        "tiempo_diarizacion"
                    ]
                    for r in ramas
                ),

            "transcription":
                sum(
                    r[
                        "tiempo_transcripcion"
                    ]
                    for r in ramas
                ),

            "fusion":
                tiempo_fusion,

            "total":
                tiempo_total,
        },
    }


# ============================================================
# EJECUCIÓN MANUAL DE PRUEBA
# ============================================================

if __name__ == "__main__":

    procesar_llamada(
        archivo_entrada=
            "input/axon_test_150s.mp3",

        nombre_ejecutivo=None,

        nombre_cliente=None,

        terceros_posibles=True,

        idioma="es",

        min_hablantes=2,
        max_hablantes=3,

        min_hablantes_por_canal=1,
        max_hablantes_por_canal=2,

        modo_canales="auto",

        umbral_correlacion_duplicado=0.95,

        modo_transcripcion="rapido",

        dispositivo_asr="cpu",

        dispositivo_diarizacion="cpu",

        carpeta_temp="temp",

        carpeta_salida="output",

        nombre_experimento=None,
    )