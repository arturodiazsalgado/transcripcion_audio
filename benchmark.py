from __future__ import annotations

import csv
import os
import time
from pathlib import Path


# ============================================================
# DLLs WINDOWS: FFMPEG + CUDA + CUDNN
# ============================================================

FFMPEG_SHARED = Path(
    r"C:\Users\IronD\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-9.1-full_build-shared\bin"
)

CUDA_BIN = Path(
    r"C:\Program Files\NVIDIA GPU Computing Toolkit"
    r"\CUDA\v12.6\bin"
)

CUDNN_BIN = Path(
    r"C:\Program Files\NVIDIA\CUDNN"
    r"\v9.29\bin\12.9\x64"
)


DLL_DIRS = [
    FFMPEG_SHARED,
    CUDA_BIN,
    CUDNN_BIN,
]


# ============================================================
# VERIFICAR CARPETAS
# ============================================================

for carpeta in DLL_DIRS:
    if not carpeta.exists():
        raise FileNotFoundError(
            f"No existe la carpeta:\n{carpeta}"
        )


# ============================================================
# PONER DLLs PRIMERO EN PATH
# ============================================================

os.environ["PATH"] = (
    os.pathsep.join(
        str(carpeta)
        for carpeta in DLL_DIRS
    )
    + os.pathsep
    + os.environ.get("PATH", "")
)


# ============================================================
# WINDOWS: REGISTRAR CARPETAS DE DLL
# ============================================================

_DLL_DIR_HANDLES = []

if os.name == "nt":
    for carpeta in DLL_DIRS:
        _DLL_DIR_HANDLES.append(
            os.add_dll_directory(
                str(carpeta)
            )
        )


# ============================================================
# IMPORTAR PIPELINE DESPUÉS DE CONFIGURAR DLLs
# ============================================================

from main_function import procesar_llamada


# ============================================================
# CONFIGURACIÓN
# ============================================================

ARCHIVO = "input/axon_test_30s.mp3"

MIN_SPEAKERS = 2
MAX_SPEAKERS = 2

RUN_ID = "run06"

CARPETA_SALIDA = Path("output")

CSV_SALIDA = (
    CARPETA_SALIDA
    / f"benchmark_{RUN_ID}.csv"
)


# ============================================================
# PRUEBAS
# ============================================================

PRUEBAS = [
    {
        "nombre": "large_cpu_cpu",
        "modo": "calidad",
        "asr": "cpu",
        "diar": "cpu",
    },

    {
        "nombre": "large_cuda_cpu",
        "modo": "calidad",
        "asr": "cuda",
        "diar": "cpu",
    },
]


# ============================================================
# GUARDAR CSV
# ============================================================

def guardar_csv(
    resultados: list[dict],
) -> None:

    if not resultados:
        return

    columnas = list(
        resultados[0].keys()
    )

    with CSV_SALIDA.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as archivo_csv:

        writer = csv.DictWriter(
            archivo_csv,
            fieldnames=columnas,
        )

        writer.writeheader()

        writer.writerows(
            resultados
        )


# ============================================================
# COMPROBACIÓN TORCHCODEC
# ============================================================

def probar_torchcodec() -> None:

    print("=" * 80)
    print("COMPROBACIÓN TORCHCODEC / FFMPEG")
    print("=" * 80)

    print(
        f"FFmpeg Shared: {FFMPEG_SHARED}"
    )

    try:
        from torchcodec.decoders import AudioDecoder

        decoder = AudioDecoder(
            str(
                Path(ARCHIVO)
                .expanduser()
                .resolve()
            )
        )

        print(
            "TorchCodec decode: OK"
        )

        # Mantener referencia hasta completar
        # la comprobación.
        _ = decoder

    except Exception as error:

        print(
            "\nTorchCodec decode: ERROR"
        )

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        raise

    print("=" * 80)


# ============================================================
# EJECUCIÓN
# ============================================================

def main() -> None:

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # PRECHECK
    # --------------------------------------------------------

    probar_torchcodec()

    resultados = []

    inicio_benchmark = (
        time.perf_counter()
    )

    total_pruebas = len(
        PRUEBAS
    )

    print()
    print("=" * 80)
    print("BENCHMARK CALL TRANSCRIBER")
    print("=" * 80)

    print(
        f"Audio:       {ARCHIVO}"
    )

    print(
        f"Speakers:    "
        f"{MIN_SPEAKERS}-"
        f"{MAX_SPEAKERS}"
    )

    print(
        f"Pruebas:     {total_pruebas}"
    )

    print("=" * 80)

    # ========================================================
    # EJECUTAR PRUEBAS
    # ========================================================

    for numero, prueba in enumerate(
        PRUEBAS,
        start=1,
    ):

        print()
        print("#" * 80)

        print(
            f"PRUEBA "
            f"{numero}/"
            f"{total_pruebas}"
        )

        print("#" * 80)

        print(
            f"Nombre:          "
            f"{prueba['nombre']}"
        )

        print(
            f"Modo ASR:        "
            f"{prueba['modo']}"
        )

        print(
            f"ASR device:      "
            f"{prueba['asr']}"
        )

        print(
            f"Diar. device:    "
            f"{prueba['diar']}"
        )

        print(
            f"Speakers:        "
            f"{MIN_SPEAKERS}-"
            f"{MAX_SPEAKERS}"
        )

        print("#" * 80)

        inicio_prueba = (
            time.perf_counter()
        )

        try:

            resultado = procesar_llamada(
                archivo_entrada=ARCHIVO,

                modo_transcripcion=
                    prueba["modo"],

                dispositivo_asr=
                    prueba["asr"],

                dispositivo_diarizacion=
                    prueba["diar"],

                min_hablantes=
                    MIN_SPEAKERS,

                max_hablantes=
                    MAX_SPEAKERS,

                nombre_experimento=
                    RUN_ID,
            )

            tiempo_externo = (
                time.perf_counter()
                - inicio_prueba
            )

            # =================================================
            # RAMA PRINCIPAL
            # =================================================

            ramas = resultado.get(
                "branches",
                [],
            )

            primera_rama = (
                ramas[0]
                if ramas
                else {}
            )

            # =================================================
            # SPEAKERS
            # =================================================

            speakers = (
                primera_rama.get(
                    "speakers_detectados"
                )
                or primera_rama.get(
                    "speakers"
                )
                or []
            )

            # =================================================
            # TIEMPOS
            # =================================================

            timing = resultado.get(
                "timing",
                {},
            )

            duracion_audio = (
                resultado.get(
                    "audio_duration_seconds"
                )
            )

            tiempo_diarizacion = (
                timing.get(
                    "diarization"
                )
            )

            tiempo_transcripcion = (
                timing.get(
                    "transcription"
                )
            )

            tiempo_total = (
                timing.get(
                    "total",
                    tiempo_externo,
                )
            )

            # =================================================
            # RTF
            # =================================================

            rtf_diarizacion = None
            rtf_transcripcion = None
            rtf_total = None

            if (
                duracion_audio
                and duracion_audio > 0
            ):

                if tiempo_diarizacion is not None:
                    rtf_diarizacion = (
                        tiempo_diarizacion
                        / duracion_audio
                    )

                if tiempo_transcripcion is not None:
                    rtf_transcripcion = (
                        tiempo_transcripcion
                        / duracion_audio
                    )

                if tiempo_total is not None:
                    rtf_total = (
                        tiempo_total
                        / duracion_audio
                    )

            # =================================================
            # FILA RESULTADO
            # =================================================

            fila = {
                "run_id":
                    RUN_ID,

                "test":
                    prueba["nombre"],

                "status":
                    "OK",

                "modo_asr":
                    prueba["modo"],

                "asr_device":
                    prueba["asr"],

                "diarization_device":
                    prueba["diar"],

                "min_speakers":
                    MIN_SPEAKERS,

                "max_speakers":
                    MAX_SPEAKERS,

                "detected_speakers":
                    len(speakers),

                "speaker_ids":
                    "|".join(speakers),

                "transcription_model":
                    primera_rama.get(
                        "modelo_transcripcion",
                        "",
                    ),

                "transcription_backend":
                    primera_rama.get(
                        "backend_transcripcion",
                        "",
                    ),

                "compute_type":
                    primera_rama.get(
                        "compute_type_transcripcion",
                        "",
                    ),

                "diarization_model":
                    primera_rama.get(
                        "modelo_diarizacion",
                        "",
                    ),

                "audio_duration_seconds":
                    duracion_audio,

                "diarization_seconds":
                    tiempo_diarizacion,

                "transcription_seconds":
                    tiempo_transcripcion,

                "total_seconds":
                    tiempo_total,

                "diarization_rtf":
                    rtf_diarizacion,

                "transcription_rtf":
                    rtf_transcripcion,

                "total_rtf":
                    rtf_total,

                "json":
                    str(
                        resultado.get(
                            "json",
                            "",
                        )
                    ),

                "txt":
                    str(
                        resultado.get(
                            "txt",
                            "",
                        )
                    ),

                "error":
                    "",
            }

            resultados.append(
                fila
            )

            print()
            print(
                "PRUEBA OK"
            )

            print(
                f"Diarización: "
                f"{tiempo_diarizacion:.2f} s"
            )

            print(
                f"Transcripción: "
                f"{tiempo_transcripcion:.2f} s"
            )

            print(
                f"Total: "
                f"{tiempo_total:.2f} s"
            )

            if rtf_transcripcion is not None:

                print(
                    f"RTF ASR: "
                    f"{rtf_transcripcion:.3f}"
                )

        # ====================================================
        # ERROR
        # ====================================================

        except Exception as error:

            tiempo_externo = (
                time.perf_counter()
                - inicio_prueba
            )

            fila = {
                "run_id":
                    RUN_ID,

                "test":
                    prueba["nombre"],

                "status":
                    "ERROR",

                "modo_asr":
                    prueba["modo"],

                "asr_device":
                    prueba["asr"],

                "diarization_device":
                    prueba["diar"],

                "min_speakers":
                    MIN_SPEAKERS,

                "max_speakers":
                    MAX_SPEAKERS,

                "detected_speakers":
                    "",

                "speaker_ids":
                    "",

                "transcription_model":
                    "",

                "transcription_backend":
                    "",

                "compute_type":
                    "",

                "diarization_model":
                    "",

                "audio_duration_seconds":
                    "",

                "diarization_seconds":
                    "",

                "transcription_seconds":
                    "",

                "total_seconds":
                    tiempo_externo,

                "diarization_rtf":
                    "",

                "transcription_rtf":
                    "",

                "total_rtf":
                    "",

                "json":
                    "",

                "txt":
                    "",

                "error":
                    (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
            }

            resultados.append(
                fila
            )

            print()
            print(
                "PRUEBA FALLIDA"
            )

            print(
                f"{type(error).__name__}: "
                f"{error}"
            )

        # ----------------------------------------------------
        # GUARDAR INMEDIATAMENTE
        # ----------------------------------------------------

        guardar_csv(
            resultados
        )

    # ========================================================
    # RESUMEN
    # ========================================================

    tiempo_benchmark = (
        time.perf_counter()
        - inicio_benchmark
    )

    exitosas = sum(
        fila["status"] == "OK"
        for fila in resultados
    )

    fallidas = (
        len(resultados)
        - exitosas
    )

    print()
    print("=" * 80)
    print("BENCHMARK TERMINADO")
    print("=" * 80)

    print(
        f"Pruebas totales : "
        f"{len(resultados)}"
    )

    print(
        f"Exitosas        : "
        f"{exitosas}"
    )

    print(
        f"Fallidas        : "
        f"{fallidas}"
    )

    print(
        f"Tiempo total    : "
        f"{tiempo_benchmark:.2f} s"
    )

    print(
        f"CSV             : "
        f"{CSV_SALIDA}"
    )

    print("=" * 80)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    main()